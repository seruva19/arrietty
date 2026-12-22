from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


def backend_exports(*, backend: str, title: str, variants: list[str], default: str) -> dict[str, Any]:
    model, runtime, trainer = f"model_{backend}", f"runtime_{backend}", f"trainer_{backend}"
    conditioning, sampling = f"{backend}_conditioning", f"{backend}_sampling"

    def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
        fields = [
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
            {"key": "reference_audio_column", "label": "Reference Audio", "kind": "string", "section": "Dataset", "default": "reference_audio_path"},
            {"key": "reference_audio", "label": "Inference Reference", "kind": "path", "section": "Inference", "default": ""},
        ]
        if backend == "audiogen":
            fields = fields[:1]  # text only: AudioGen refuses waveform conditioning
        if backend == "jasco":
            fields += [
                {"key": "chords_column", "label": "Chords JSON", "kind": "string", "section": "Controls", "default": "chords"},
                {"key": "drums_audio_column", "label": "Drums Audio", "kind": "string", "section": "Controls", "default": "drums_audio_path"},
                {"key": "chords", "label": "Inference Chords JSON", "kind": "string", "section": "Inference", "default": "[]"},
                {"key": "drums_audio", "label": "Inference Drums", "kind": "path", "section": "Inference", "default": ""},
            ]
        if backend == "musicgen_style":
            fields += [
                {"key": "style_excerpt_seconds", "label": "Style Excerpt", "kind": "number", "section": "Style", "default": 3.0},
                {"key": "style_quantizers", "label": "Style Quantizers", "kind": "integer", "section": "Style", "default": 3},
            ]
        sample_fields = [
            {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.0},
            {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
            {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 250},
            {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.0},
            {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
        ]
        if backend == "magnet":
            sample_fields.append({"key": "decoding_steps", "label": "Decoding Steps", "kind": "string", "section": "Sampling", "default": "20,10,10,10"})
        return {
            model: model_node_spec(node_type=model, title=f"{title} Model", description=f"Official {title} checkpoint.", backend=backend, canvas_key=model, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": default, "options": variants},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults[f"{backend}_checkpoints"]},
                {"key": "vendor_repo", "label": "AudioCraft Source", "kind": "path", "section": "Paths", "default": defaults["audiocraft_vendor"]},
            ]),
            runtime: runtime_node_spec(node_type=runtime, title=f"{title} Runtime", description="Shared AudioCraft LoRA runtime.", backend=backend, canvas_key=runtime, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
            conditioning: policy_node_spec(node_type=conditioning, title=f"{title} Conditioning", description="Training and generation conditioning columns.", backend=backend, role="conditioning_policy", canvas_key=conditioning, output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=[field["key"] for field in fields[:2]], fields=fields),
            sampling: policy_node_spec(node_type=sampling, title=f"{title} Sampling", description="Model-specific generation controls.", backend=backend, role="sampler_policy", canvas_key=sampling, output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["duration_seconds", "temperature"], fields=sample_fields),
            trainer: trainer_node_spec(node_type=trainer, title=f"{title} Trainer", description="LoRA adaptation of the AudioCraft transformer.", backend=backend, canvas_key=trainer, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [backend]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [backend]},
            ]),
        }

    def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
        return [node_payload(defs[conditioning], "conditioning"), node_payload(defs[sampling], "sampler")]

    def build_template_extra_edges() -> list[dict[str, str]]:
        return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]

    def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
        return [node_payload(defs[conditioning], "conditioning"), node_payload(defs[sampling], "sampler")]

    def build_inference_extra_edges() -> list[dict[str, str]]:
        return [{"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]

    def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
        cond, sample = params(optional_inputs.get("conditioning")), params(optional_inputs.get("sampler"))
        payload["trainer"]["vendor_repo"] = str(model_node["params"]["vendor_repo"])
        payload["audiocraft"] = {
            "caption_column": str(cond.get("caption_column", "caption")), "reference_audio_column": str(cond.get("reference_audio_column", "reference_audio_path")),
            "reference_audio": str(cond.get("reference_audio", "")),
            "chords_column": str(cond.get("chords_column", "chords")), "drums_audio_column": str(cond.get("drums_audio_column", "drums_audio_path")),
            "chords": str(cond.get("chords", "[]")), "drums_audio": str(cond.get("drums_audio", "")),
            "style_excerpt_seconds": float(cond.get("style_excerpt_seconds", 3.0)), "style_quantizers": int(cond.get("style_quantizers", 3)),
            "duration_seconds": float(sample.get("duration_seconds", 10.0)), "temperature": float(sample.get("temperature", 1.0)),
            "top_k": int(sample.get("top_k", 250)), "top_p": float(sample.get("top_p", 0.0)), "guidance_scale": float(sample.get("guidance_scale", 3.0)),
            "decoding_steps": str(sample.get("decoding_steps", "20,10,10,10")),
        }

    return {"BACKEND": backend, "GRAPH_NAME": title, "RUNTIME_CONTRACT": {"train": ("native", "arrietty.training.audiocraft", "train_audiocraft_lora"), "generate": ("native", "arrietty.training.audiocraft", "generate_audiocraft")},
            "OPTIMIZATION_CAPABILITIES": {"frozen_int8": True, "frozen_nf4": True, "gradient_checkpointing": True,
                                          "frozen_quantization_modes": ("train", "generate"),
                                          "transformer_block_swap_modes": ("train", "generate")},
            "MODEL_NODE_TYPE": model, "RUNTIME_NODE_TYPE": runtime, "TRAINER_NODE_TYPE": trainer, "OUTPUT_SUFFIX": f"node-{backend}",
            "CLIP_WINDOW_OVERRIDES": {"max_duration": 10 if backend in {"jasco", "magnet", "audiogen"} else 30}, "ADAPTER_TARGETS": "out_proj,linear1,linear2",
            "LORA_OVERRIDES": {"rank": 16, "alpha": 32, "target_modules": "out_proj,linear1,linear2"}, "CHECKPOINT_OVERRIDES": {"save_every": 1},
            "SAMPLE_OVERRIDES": {"sample_every_n_epochs": 1, "sample_subdir": "samples"}, "NODE_TYPE_ORDER": [model, runtime, conditioning, sampling, trainer],
            "build_node_definitions": build_node_definitions, "build_template_extra_nodes": build_template_extra_nodes, "build_template_extra_edges": build_template_extra_edges,
            "build_inference_extra_nodes": build_inference_extra_nodes, "build_inference_extra_edges": build_inference_extra_edges, "extend_compile_payload": extend_compile_payload}
