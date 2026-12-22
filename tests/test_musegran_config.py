from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.config_musegran import SAMPLERS
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.model_backends import musegran


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


@pytest.mark.parametrize("variant", ["Qo", "Co"])
def test_musegran_variants_compile_and_roundtrip(tmp_path: Path, variant: str) -> None:
    graph = _template_graph(tmp_path, "musegran")
    _node(graph, "model")["params"]["model_variant"] = variant
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.model_variant == variant
    assert config.trainer.auto_download_checkpoints is False
    assert config.musegran.data_mode == "audio"
    assert RunConfig.from_dict(config.to_dict(), base_dir=tmp_path).to_dict() == config.to_dict()


def test_musegran_inference_exposes_all_controls(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "musegran")
    _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.musegran.music_key == "C major"
    assert config.musegran.sigma_max == 80.0
    assert config.musegran.sampler_type == "dpmpp-3m-sde"
    defs = musegran.build_node_definitions(tmp_path, {})
    keys = {field["key"] for name in ("musegran_data", "musegran_conditioning", "musegran_sampling") for field in defs[name]["fields"]}
    assert keys == {
        "data_mode", "audio_column", "caption_column", "latent_column", "key_column", "bpm_column", "beat_path_column", "structure_column",
        "prompt", "negative_prompt", "duration_seconds", "bpm", "meter", "music_key", "structure_segments_json",
        "steps", "cfg_scale", "sampler_type", "sigma_min", "sigma_max", "seed",
    }
    sampler_field = next(field for field in defs["musegran_sampling"]["fields"] if field["key"] == "sampler_type")
    assert tuple(sampler_field["options"]) == SAMPLERS
    assert "euler" not in SAMPLERS


@pytest.mark.parametrize("variant", ["Qo", "Co"])
@pytest.mark.parametrize("inference", [False, True])
def test_musegran_compiled_defaults_reach_peft_as_all_linear_string(tmp_path: Path, variant: str, inference: bool) -> None:
    from types import SimpleNamespace

    from arrietty.training.musegran import _apply_lora

    graph = (_inference_template_graph if inference else _template_graph)(tmp_path, "musegran")
    _node(graph, "model")["params"]["model_variant"] = variant
    if inference:
        _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    config = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)
    assert config.lora.target_modules == ["all-linear"]
    assert (config.lora.rank, config.lora.alpha) == (64, 128)
    observed = []
    wrapper = SimpleNamespace(model=object())
    wrapper.apply_lora = lambda: observed.append(wrapper._lora_cfg)
    _apply_lora(config, SimpleNamespace(model=wrapper))
    assert observed[0]["target_modules"] == "all-linear"
    assert isinstance(observed[0]["target_modules"], str)
    assert (observed[0]["rank"], observed[0]["alpha"]) == (64, 128)


def test_musegran_explicit_custom_targets_survive_compile_and_runtime(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from arrietty.training.musegran import _apply_lora

    graph = _template_graph(tmp_path, "musegran")
    _node(graph, "adapter-targeting")["params"]["target_modules"] = "to_qkv,to_out"
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.lora.target_modules == ["to_qkv", "to_out"]
    wrapper = SimpleNamespace(model=object(), apply_lora=lambda: None)
    _apply_lora(config, SimpleNamespace(model=wrapper))
    assert wrapper._lora_cfg["target_modules"] == ["to_qkv", "to_out"]


@pytest.mark.parametrize("dropout", [0.0, 0.1, 0.27])
def test_musegran_dropout_reaches_actual_peft_config(dropout: float) -> None:
    import ast
    from types import MethodType, SimpleNamespace

    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from arrietty.training.musegran import _apply_lora

    path = Path(__file__).resolve().parents[1] / "vendor/MuseGran/musegran/models/diffusion.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wrapper_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DiTWrapper")
    setup = next(node for node in wrapper_class.body if isinstance(node, ast.FunctionDef) and node.name == "_setup_lora")
    namespace = {"nn": torch.nn, "LoraConfig": peft.LoraConfig, "get_peft_model": peft.get_peft_model}
    exec(compile(ast.Module(body=[setup], type_ignores=[]), str(path), "exec"), namespace)
    wrapper = SimpleNamespace(model=torch.nn.Sequential(torch.nn.Linear(128, 128)))
    wrapper.apply_lora = lambda: MethodType(namespace["_setup_lora"], wrapper)(wrapper._lora_cfg)
    config = SimpleNamespace(lora=SimpleNamespace(rank=64, alpha=128, dropout=dropout, target_modules=["all-linear"]))
    actual = _apply_lora(config, SimpleNamespace(model=wrapper)).peft_config["default"]
    assert (actual.r, actual.lora_alpha, actual.lora_dropout) == (64, 128, dropout)


@pytest.mark.parametrize("filename", ["example.yaml", "variant-co.yaml"])
def test_published_musegran_examples_preserve_all_linear_selector(filename: str) -> None:
    from arrietty.config import load_run_config

    path = Path(__file__).resolve().parents[1] / "configs/musegran" / filename
    config = load_run_config(path)
    assert config.lora.target_modules == ["all-linear"]


def test_musegran_rejects_download_invalid_variant_and_structure(tmp_path: Path) -> None:
    payload = compile_graph_spec(_template_graph(tmp_path, "musegran"), project_root=tmp_path).config.to_dict()
    payload["trainer"]["model_variant"] = "bad"
    with pytest.raises(ConfigError, match="Qo or Co"):
        RunConfig.from_dict(payload, base_dir=tmp_path)
    payload["trainer"]["model_variant"] = "Qo"
    payload["trainer"]["auto_download_checkpoints"] = True
    with pytest.raises(ConfigError, match="automatic checkpoint download"):
        RunConfig.from_dict(payload, base_dir=tmp_path)
    payload["trainer"]["auto_download_checkpoints"] = False
    payload["musegran"]["structure_segments_json"] = "{}"
    with pytest.raises(ConfigError, match="JSON list"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_musegran_runtime_contract_and_readiness() -> None:
    assert musegran.RUNTIME_CONTRACT == {
        "train": ("native", "arrietty.training.musegran", "train_musegran"),
        "generate": ("native", "arrietty.training.musegran", "generate_musegran"),
    }
    assert musegran.READINESS["support"] == "implemented"


def test_musegran_vendor_source_is_registered_for_installed_and_checkout_runs(tmp_path: Path) -> None:
    from arrietty.training.runtime_prepare import validate_vendor_repo
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS, VENDOR_SOURCES
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert BUNDLED_VENDOR_DIRS["musegran"] == "MuseGran"
    assert VENDOR_SOURCES["musegran"].revision == "30004b8562f52c73e0a909133793cc232dbe3e9a"
    assert "musegran/models/builder.py" in VENDOR_CONTRACTS["musegran"].required_files
    config = compile_graph_spec(_template_graph(tmp_path, "musegran"), project_root=tmp_path).config
    config.trainer.vendor_repo = Path(__file__).resolve().parents[1] / "vendor" / "MuseGran"
    validate_vendor_repo(config)


@pytest.mark.parametrize("mode", ["train", "generate"])
@pytest.mark.parametrize("origin", ["template", "Qo", "Co"])
def test_musegran_graphs_resolve_the_shipped_vendor_tree(
    project_root: Path, tmp_path: Path, mode: str, origin: str,
) -> None:
    import json

    from arrietty.training.musegran import _vendor_root

    root = project_root.resolve()
    if origin == "template":
        factory = _template_graph if mode == "train" else _inference_template_graph
        graph = factory(root, "musegran")
    else:
        stem = "training" if mode == "train" else "inference"
        suffix = "-co" if origin == "Co" else ""
        graph_path = root / "configs" / "musegran" / f"workflow-{stem}{suffix}.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    if mode == "generate":
        _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=root).config
    assert config.run_mode == mode
    resolved = _vendor_root(config)
    assert resolved == root / "vendor" / "MuseGran"
    assert (resolved / "musegran" / "models" / "builder.py").is_file()
