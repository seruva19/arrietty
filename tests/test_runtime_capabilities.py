from pathlib import Path

import torch

from arrietty.graph_catalog import _node_type_map
from arrietty.runtime_capabilities import enable_gradient_checkpointing


def _runtime_keys(definitions: dict, backend: str) -> set[str]:
    return {field["key"] for field in definitions[f"runtime_{backend}"]["fields"]}


def test_runtime_nodes_only_expose_backend_supported_controls(project_root: Path) -> None:
    definitions = _node_type_map(project_root)

    assert "offload_encoder" in _runtime_keys(definitions, "acestep")
    assert "offload_encoder" in _runtime_keys(definitions, "diffrhythm2")
    assert all(
        "offload_encoder" not in _runtime_keys(definitions, backend)
        for backend in ("heartlib", "musicgen", "shao", "yue")
    )
    assert "num_workers" in _runtime_keys(definitions, "muse")
    assert "num_workers" not in _runtime_keys(definitions, "musicgen")
    assert "gradient_checkpointing" in _runtime_keys(definitions, "heartlib")
    assert "gradient_checkpointing" in _runtime_keys(definitions, "diffrhythm2")
    assert "gradient_checkpointing" not in _runtime_keys(definitions, "stable_audio3")
    assert _runtime_keys(definitions, "stable_audio3") == {
        "auto_download_checkpoints", "batch_size", "num_workers",
    }
    assert "device" not in _runtime_keys(definitions, "muse")


def test_backend_templates_hide_unsupported_optimizer_and_scheduler_controls(project_root: Path) -> None:
    from arrietty.graph_templates import _template_graph

    stable = _template_graph(project_root, "stable_audio3")
    funmusic = _template_graph(project_root, "funmusic")

    assert next(node for node in stable["nodes"] if node["id"] == "optimizer")["hidden_fields"] == ["weight_decay"]
    assert set(next(node for node in stable["nodes"] if node["id"] == "scheduler")["hidden_fields"]) == {
        "scheduler_type", "warmup_steps",
    }
    assert next(node for node in funmusic["nodes"] if node["id"] == "optimizer")["hidden_fields"] == ["weight_decay"]
    assert next(node for node in funmusic["nodes"] if node["id"] == "scheduler")["hidden_fields"] == ["scheduler_type"]
    assert next(node for node in stable["nodes"] if node["id"] == "training-log")["hidden_fields"] == ["log_heavy_every"]
    acestep = _template_graph(project_root, "acestep")
    assert "hidden_fields" not in next(node for node in acestep["nodes"] if node["id"] == "training-log")


def test_runtime_precision_uses_runner_canonical_fp32(project_root: Path) -> None:
    definitions = _node_type_map(project_root)
    precision = next(field for field in definitions["runtime_yue"]["fields"] if field["key"] == "precision")

    assert precision["options"] == ["bf16", "fp16", "fp32"]


def test_precompute_policy_keeps_node_but_hides_unsupported_subfeatures(project_root: Path) -> None:
    from arrietty.graph_templates import _template_graph

    funmusic = next(node for node in _template_graph(project_root, "funmusic")["nodes"] if node["id"] == "precompute-cache")
    muse = next(node for node in _template_graph(project_root, "muse")["nodes"] if node["id"] == "precompute-cache")
    stable = next(node for node in _template_graph(project_root, "stable_audio3")["nodes"] if node["id"] == "precompute-cache")

    assert set(funmusic["hidden_fields"]) == {"vae_latents", "conditioning_embeddings"}
    assert muse["hidden_fields"] == ["vae_latents"]
    assert stable["hidden_fields"] == ["conditioning_embeddings"]


def test_gradient_checkpointing_helper_supports_old_transformers_signature() -> None:
    class Config:
        use_cache = True

    class Model:
        config = Config()
        inputs_enabled = False
        checkpointing_enabled = False

        def enable_input_require_grads(self) -> None:
            self.inputs_enabled = True

        def gradient_checkpointing_enable(self) -> None:
            self.checkpointing_enabled = True

    model = Model()
    enable_gradient_checkpointing(model)

    assert model.config.use_cache is False
    assert model.inputs_enabled is True
    assert model.checkpointing_enabled is True


def test_gradient_checkpointing_helper_requires_grad_for_supplied_embeddings() -> None:
    class Model(torch.nn.Module):
        def gradient_checkpointing_enable(self, **_kwargs) -> None:
            pass

        def forward(self, *, inputs_embeds: torch.Tensor) -> torch.Tensor:
            return inputs_embeds

    model = Model()
    enable_gradient_checkpointing(model)
    embeddings = torch.zeros(1, 2, 3)

    result = model(inputs_embeds=embeddings)

    assert result.requires_grad is True
    assert model._arrietty_checkpoint_input_hook is not None


def test_gradient_checkpointing_falls_back_when_hf_hook_raises_value_error() -> None:
    class Block(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

    class IncompatibleHFModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([Block(), Block()])

        def gradient_checkpointing_enable(self, **_kwargs) -> None:
            raise ValueError("IncompatibleHFModel is not compatible with gradient checkpointing")

    class LeafIncompatibleModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": True})()
            self.input_grads_called = False

        def enable_input_require_grads(self) -> None:
            self.input_grads_called = True

        def gradient_checkpointing_enable(self, **_kwargs) -> None:
            raise ValueError("LeafIncompatibleModel is not compatible with gradient checkpointing")

    fallback_model = IncompatibleHFModel()
    assert enable_gradient_checkpointing(fallback_model) is True
    assert fallback_model._arrietty_gc_installed is True

    leaf_model = LeafIncompatibleModel()
    assert enable_gradient_checkpointing(leaf_model) is False
    assert leaf_model.config.use_cache is True
    assert leaf_model.input_grads_called is False
    assert getattr(leaf_model, "_arrietty_checkpoint_input_hook", None) is None
