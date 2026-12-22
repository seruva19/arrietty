"""CPU-only coverage from the SA3 workflow to the pinned vendor CLI."""
from __future__ import annotations

import argparse
import ast
import math
import sys
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.stable_audio3 import build_stable_audio3_generate_commands


_VENDOR_REPO = (Path(__file__).resolve().parents[1] / "vendor" / "stable-audio-3").resolve()
_VENDOR_PACKAGE = _VENDOR_REPO / "stable_audio_3"


def _workflow(root: Path):
    graph = _inference_template_graph(root, "stable_audio3")
    assert graph["version"] == 8
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes["model-assets"]["type"] == "assets_stable_audio3"
    assert nodes["runtime"]["type"] == "runtime_stable_audio3"
    assert nodes["inference"]["type"] == "inference_stable_audio3"
    assert nodes["inference"]["params"]["output_policy"] == "run_relative"
    for source, port in (("model-assets", "assets"), ("runtime", "runtime")):
        assert any(
            edge["source"] == source
            and edge["source_port"] == port
            and edge["target"] == "inference"
            and edge["target_port"] == port
            for edge in graph["edges"]
        )

    nodes["model"]["params"].update(
        model_variant="medium-base",
        checkpoints_dir=str(root / "checkpoints"),
        vendor_repo=str(_VENDOR_REPO),
    )
    nodes["model-assets"]["params"].update(download_checkpoints=False, offline_mode=True)
    nodes["runtime"]["params"].update(device="cpu", precision="fp32")
    nodes["checkpoint-stack"]["params"].update(
        selected_checkpoint_path=str(root / "selected.ckpt"),
        selected_checkpoint_step=12,
    )
    nodes["generation-prompt"]["params"].update(style_prompt="warm piano", cfg_strength=3.25)
    return graph, nodes


def _run_pinned_cli(command, monkeypatch):
    import torch

    # Use the actual pinned parametrization and setter with a tiny CPU model.
    lora_path = _VENDOR_PACKAGE / "models" / "lora" / "model.py"
    tree = ast.parse(lora_path.read_text(encoding="utf-8"), filename=str(lora_path))
    wanted = {"LoRAParametrization", "set_lora_strength", "_iter_lora_params"}
    selected = [
        node for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted
    ]
    assert {node.name for node in selected} == wanted
    lora_namespace = {"torch": torch, "nn": torch.nn, "math": math}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(lora_path), "exec"), lora_namespace)

    weight = torch.arange(1, 25, dtype=torch.float32).reshape(4, 6)
    adapter = lora_namespace["LoRAParametrization"](
        6, 4, rank=2, lora_alpha=4, adapter_type="dora-rows", W0=weight,
    )
    with torch.no_grad():
        adapter.lora_A.fill_(0.7)
        adapter.lora_B.fill_(-0.3)
        adapter.magnitude.fill_(2.0)
        adapter.lora_strength.fill_(-3.0)

    generated_audio = object()

    class TinyModel:
        def __init__(self):
            self.calls = []
            self.generation = None
            self.adapter = adapter
            self.model = torch.nn.Module()
            self.model.add_module("lora", adapter)
            self.model.sample_rate = 44_100

        def load_lora(self, paths):
            self.calls.append(("load_lora", tuple(paths)))

        def set_lora_strength(self, strength, *, lora_index=None):
            self.calls.append(("set_lora_strength", strength, lora_index))
            lora_namespace["set_lora_strength"](self.model, strength, lora_index=lora_index)

        def generate(self, **kwargs):
            self.calls.append(("generate",))
            self.generation = kwargs
            return generated_audio

    model = TinyModel()

    class ModelFactory:
        @staticmethod
        def from_pretrained(model_name, *, device, model_half):
            model.calls.append(("from_pretrained", model_name, device, model_half))
            return model

    def save_output(audio, sample_rate, output_path, batch_size):
        assert audio is generated_audio
        model.calls.append(("save", sample_rate, output_path, batch_size))

    # Execute the actual vendor main and parser; only model construction,
    # generation, checkpoint loading, and audio writing are replaced.
    cli_path = _VENDOR_PACKAGE / "cli.py"
    cli_tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    main = next(node for node in cli_tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    cli_namespace = {"argparse": argparse, "StableAudioModel": ModelFactory, "_save_output": save_output}
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(cli_path), "exec"), cli_namespace)
    vendor_args = command[command.index("--") + 1:]
    monkeypatch.setattr(sys, "argv", ["stable-audio", *vendor_args])
    cli_namespace["main"]()
    return model, weight


def test_strength_field_is_visible_and_sa3_specific(tmp_path):
    catalog = _node_type_map(tmp_path)
    fields = catalog["inference_stable_audio3"]["fields"]
    matches = [field for field in fields if field["key"] == "lora_strength"]
    assert len(matches) == 1
    field = matches[0]
    cfg = next(item for item in catalog["generation_prompt"]["fields"] if item["key"] == "cfg_strength")
    assert field["kind"] == cfg["kind"] == "number"
    assert field["default"] == 1.0
    assert field["section"] == "Comparison"
    assert "CFG" in field["help"] and "0" in field["help"] and "1" in field["help"]
    assert all(item["key"] != "lora_strength" for item in catalog["inference_musicgen"]["fields"])

    for build_graph in (_inference_template_graph, _template_graph):
        graph = build_graph(tmp_path, "stable_audio3")
        inference = next(node for node in graph["nodes"] if node["id"] == "inference")
        assert inference["params"]["lora_strength"] == 1.0
        assert "lora_strength" not in inference.get("hidden_fields", [])


@pytest.mark.parametrize("strength", [0, 1])
def test_graph_strength_reaches_pinned_cli_and_dora(tmp_path, monkeypatch, strength):
    import torch

    graph, nodes = _workflow(tmp_path)
    nodes["inference"]["params"]["lora_strength"] = strength
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    config = compiled.config

    assert config.run_mode == "generate"
    assert config.trainer.backend == "stable_audio3"
    assert config.trainer.device == "cpu"
    assert config.trainer.auto_download_checkpoints is False
    assert config.trainer.asset_offline_mode is True
    assert config.stable_audio3.lora_strength == float(strength)
    assert compiled.config_payload["stable_audio3"]["lora_strength"] == float(strength)
    assert config.eval.cfg_strength == 3.25

    (command,) = build_stable_audio3_generate_commands(config, run_dir=tmp_path / "run")
    assert command[1:3] == ["-m", "arrietty.assets.stable_audio3"]
    assert command[command.index("--entry") + 1] == "generate"
    assert command[command.index("--vendor-repo") + 1] == str(_VENDOR_REPO)
    assert "--asset-offline-mode" in command
    assert command.count("--lora-strength") == 1
    assert command[command.index("--lora-strength") + 1] == str(float(strength))
    assert command[command.index("--lora-ckpt-path") + 1] == str(config.eval.adapter_path)
    assert float(command[command.index("--cfg-scale") + 1]) == 3.25

    model, weight = _run_pinned_cli(command, monkeypatch)
    assert model.calls[:3] == [
        ("from_pretrained", "medium-base", None, True),
        ("load_lora", (str(config.eval.adapter_path),)),
        ("set_lora_strength", float(strength), None),
    ]
    assert model.calls[3] == ("generate",)
    assert model.calls[4][0] == "save"
    assert model.generation["prompt"] == "warm piano"
    assert model.generation["cfg_scale"] == 3.25
    assert model.adapter.lora_strength.item() == float(strength)
    if strength == 0:
        assert torch.equal(model.adapter(weight), weight)
    else:
        assert not torch.equal(model.adapter(weight), weight)


@pytest.mark.parametrize("setting", ["template", "missing", "none", "empty"])
def test_default_and_unset_strength_remain_one(tmp_path, setting):
    graph, nodes = _workflow(tmp_path)
    params = nodes["inference"]["params"]
    if setting == "missing":
        del params["lora_strength"]
    elif setting == "none":
        params["lora_strength"] = None
    elif setting == "empty":
        params["lora_strength"] = ""

    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.stable_audio3.lora_strength == 1.0
    (command,) = build_stable_audio3_generate_commands(config, run_dir=tmp_path / "run")
    assert float(command[command.index("--lora-strength") + 1]) == 1.0


@pytest.mark.parametrize("strength", [-0.25, 0.7, 1.25])
def test_finite_strength_is_not_clamped(tmp_path, strength):
    graph, nodes = _workflow(tmp_path)
    nodes["inference"]["params"]["lora_strength"] = strength
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.stable_audio3.lora_strength == strength
    (command,) = build_stable_audio3_generate_commands(config, run_dir=tmp_path / "run")
    assert float(command[command.index("--lora-strength") + 1]) == strength


@pytest.mark.parametrize("strength", [math.nan, math.inf, -math.inf])
def test_nonfinite_strength_fails_during_graph_compile(tmp_path, strength):
    graph, nodes = _workflow(tmp_path)
    nodes["inference"]["params"]["lora_strength"] = strength
    with pytest.raises(ConfigError, match=r"stable_audio3\.lora_strength must be finite"):
        compile_graph_spec(graph, project_root=tmp_path)
