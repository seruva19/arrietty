from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.stable_audio_open_runtime import training_config


def test_stable_audio_callback_records_actual_batch_loss_and_rejects_missing_loss(tmp_path: Path) -> None:
    from arrietty.training.stable_audio_open import _AdapterExportCallback

    metrics: list[tuple[int, int, dict[str, float]]] = []
    config = SimpleNamespace(trainer=SimpleNamespace(save_every=0))
    callback = _AdapterExportCallback(config, tmp_path, 2, lambda *args: metrics.append(args))
    trainer = SimpleNamespace(current_epoch=0, global_step=1)
    callback.on_train_batch_end(trainer, object(), torch.tensor(1.25), None, 0)
    callback.on_train_epoch_end(trainer, object())
    assert metrics == [(1, 2, {"loss": 1.25, "epoch": 1.0})]

    with pytest.raises(RuntimeError, match="without a reported training loss"):
        callback.on_train_epoch_end(trainer, object())


def test_stable_audio_open_templates_compile(tmp_path: Path) -> None:
    training = compile_graph_spec(_template_graph(tmp_path, "stable_audio_open"), project_root=tmp_path).config
    graph = _inference_template_graph(tmp_path, "stable_audio_open")
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    inference = compile_graph_spec(graph, project_root=tmp_path).config
    assert training.trainer.backend == "stable_audio_open"
    assert training.stable_audio_open.caption_column == "caption"
    assert inference.run_mode == "generate"


def test_stable_audio_open_uses_official_lora_training_contract() -> None:
    requested_lr = 3e-4
    config = SimpleNamespace(
        trainer=SimpleNamespace(learning_rate=requested_lr),
        stable_audio_open=SimpleNamespace(base_precision="bf16"),
        lora=SimpleNamespace(
            rank=16,
            alpha=16,
            dropout=0.0,
            target_modules=("to_q", "to_k", "to_v", "to_out.0"),
        ),
    )
    base = {
        "training": {
            "optimizer_configs": {
                "diffusion": {
                    "optimizer": {
                        "type": "AdamW",
                        "config": {
                            "lr": 5e-5,
                            "betas": [0.9, 0.999],
                            "weight_decay": 1e-3,
                        },
                    },
                    "scheduler": {
                        "type": "InverseLR",
                        "config": {
                            "inv_gamma": 1000000,
                            "power": 0.5,
                            "warmup": 0.99,
                        },
                    },
                }
            }
        }
    }
    original = deepcopy(base)
    payload = training_config(config, base)
    lora = payload["training"]["lora_config"]
    optimizer = payload["training"]["optimizer_configs"]["diffusion"]["optimizer"]
    assert lora["rank"] == config.lora.rank
    assert lora["include"] == list(config.lora.target_modules)
    assert payload["training"]["use_ema"] is False
    original_optimizer = original["training"]["optimizer_configs"]["diffusion"]["optimizer"]
    assert original_optimizer["config"]["lr"] == 5e-5
    assert payload["training"]["learning_rate"] == requested_lr
    assert optimizer == {
        "type": "AdamW",
        "config": {
            "lr": requested_lr,
            "betas": [0.9, 0.999],
            "weight_decay": 1e-3,
        },
    }
    assert payload["training"]["optimizer_configs"]["diffusion"]["scheduler"] == {
        "type": "InverseLR",
        "config": {"inv_gamma": 1000000, "power": 0.5, "warmup": 0.99},
    }
    assert base == original


def test_stable_audio_open_training_config_keeps_legacy_optimizer_fallback(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "stable_audio_open"), project_root=tmp_path).config
    base = {"training": {"learning_rate": 1e-5}}
    original = deepcopy(base)

    payload = training_config(config, base)

    assert payload["training"]["learning_rate"] == config.trainer.learning_rate
    assert "optimizer_configs" not in payload["training"]
    assert base == original


def test_stable_audio_open_contract_has_training_and_inference() -> None:
    from arrietty.model_backends.stable_audio_open import RUNTIME_CONTRACT

    assert RUNTIME_CONTRACT["train"][2] == "train_stable_audio_open_lora"
    assert RUNTIME_CONTRACT["generate"][2] == "generate_stable_audio_open"


def test_non_clap_metrics_import_without_laion_clap_and_clap_fails_closed() -> None:
    root = Path(__file__).resolve().parents[1]
    from arrietty.vendor_assets import bundled_vendor_source

    bundled = bundled_vendor_source("stable_audio_open")
    if os.environ.get("ARRIETTY_TEST_INSTALLED") == "1":
        assert bundled is not None and (bundled / "stable_audio_tools/__init__.py").is_file()
        vendor = bundled
    else:
        vendor = root / "vendor" / "stable-audio-tools"
    code = r'''
import importlib.abc
from pathlib import Path
import sys

vendor = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(vendor))

class BlockLaionClap(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "laion_clap" or fullname.startswith("laion_clap."):
            raise ModuleNotFoundError("blocked for release regression", name=fullname)
        return None

sys.meta_path.insert(0, BlockLaionClap())
from stable_audio_tools.training.metrics import fad_metrics
assert Path(fad_metrics.__file__).resolve().is_relative_to(vendor)
assert fad_metrics.laion_clap is None
assert fad_metrics.DiffusionMetricsCallbackDistributed
assert fad_metrics.AutoencoderMetricsCallback
try:
    fad_metrics.load_clap_model(device="cpu")
except ImportError as exc:
    assert "stable-audio-tools[metrics-clap]" in str(exc)
    assert "obsolete progressbar package" in str(exc)
else:
    raise AssertionError("CLAP loader did not fail closed without laion_clap")
'''
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(vendor)], cwd=root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_stable_audio_open_load_path_verifies_release_before_deserialize(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from arrietty.training import stable_audio_open_runtime as runtime

    root = tmp_path / "stable-audio-open-1.0"
    root.mkdir()
    (root / "model_config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    called: list[Path] = []
    monkeypatch.setattr(
        "arrietty.stable_audio_open_assets.verify_stable_audio_open_checkpoint",
        lambda path: called.append(path),
    )
    config = SimpleNamespace(trainer=SimpleNamespace(checkpoints_dir=tmp_path))
    assert runtime.ensure_assets(config) == (root / "model_config.json", root / "model.safetensors")
    assert called == [tmp_path]
