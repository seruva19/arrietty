from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params, required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "notagen", "NotaGen"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.notagen", "train_notagen_lora"), "generate": ("native", "arrietty.training.notagen", "generate_notagen")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_notagen", "runtime_notagen", "trainer_notagen"
OUTPUT_SUFFIX, ADAPTER_TARGETS = "node-notagen", "c_attn,c_proj,c_fc"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES, SAMPLE_OVERRIDES = {"save_every": 1}, {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "notagen_abc_data", "notagen_sampling", "notagen_renderer", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="NotaGen Model", description="Official hierarchical patch/character symbolic music LM.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
            {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": "notagen-x", "options": ["notagen-small", "notagen-medium", "notagen-large", "notagen-x"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["notagen_checkpoints"]},
            {"key": "vendor_repo", "label": "NotaGen Source", "kind": "path", "section": "Paths", "default": defaults["notagen_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="NotaGen Runtime", description="ABC patch encoding and hierarchical LM LoRA runtime.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "notagen_abc_data": policy(node_type="notagen_abc_data", title="NotaGen ABC Dataset", description="Maps ABC scores and period/composer/instrumentation conditioning.", role="symbolic_data_policy", canvas_key="notagen_abc_data", output_key="symbolic_data", output_label="symbolic data", output_kind="symbolic_data", summary_fields=["abc_column", "composer_column"], fields=[
            {"key": "abc_column", "label": "ABC Path Column", "kind": "string", "section": "Manifest", "default": "abc_path"},
            {"key": "period_column", "label": "Period Column", "kind": "string", "section": "Manifest", "default": "period"},
            {"key": "composer_column", "label": "Composer Column", "kind": "string", "section": "Manifest", "default": "composer"},
            {"key": "instrumentation_column", "label": "Instrumentation Column", "kind": "string", "section": "Manifest", "default": "instrumentation"},
        ]),
        "notagen_sampling": policy(node_type="notagen_sampling", title="NotaGen Symbolic Sampler", description="Patch generation limit, top-k/top-p, and temperature.", role="sampler_policy", canvas_key="notagen_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["top_k", "top_p", "temperature"], fields=[
            {"key": "max_generated_patches", "label": "Maximum Patches", "kind": "integer", "section": "Sampling", "default": 512},
            {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 9},
            {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.9},
            {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.2},
        ]),
        "notagen_renderer": policy(node_type="notagen_renderer", title="NotaGen Score Renderer", description="Writes ABC/MIDI and renders WAV; optionally uses a SoundFont.", role="renderer_policy", canvas_key="notagen_renderer", output_key="renderer", output_label="renderer", output_kind="renderer", summary_fields=["soundfont_path"], fields=[
            {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="NotaGen LoRA Trainer", description="Style adaptation on the official hierarchical language-model loss.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True, "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False, "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[key], key.removeprefix("notagen_")) for key in ("notagen_abc_data", "notagen_sampling", "notagen_renderer")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "trainer", "target_port": port} for source, port in (("abc_data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]: return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "inference", "target_port": port} for source, port in (("abc_data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, sampler, renderer = params(optional_inputs.get("symbolic_data")), params(optional_inputs.get("sampler")), params(optional_inputs.get("renderer"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo")); payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["notagen"] = {
        "abc_column": str(data.get("abc_column", "abc_path")), "period_column": str(data.get("period_column", "period")),
        "composer_column": str(data.get("composer_column", "composer")), "instrumentation_column": str(data.get("instrumentation_column", "instrumentation")),
        "soundfont_path": str(renderer.get("soundfont_path", "")), "patch_size": 16,
        "max_generated_patches": int(sampler.get("max_generated_patches", 512)), "top_k": int(sampler.get("top_k", 9)),
        "top_p": float(sampler.get("top_p", 0.9)), "temperature": float(sampler.get("temperature", 1.2)),
    }
