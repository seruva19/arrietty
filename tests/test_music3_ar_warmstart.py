from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from arrietty.training.music3_ar_training import _activate_native_adapter, _save_ar_bundle
from arrietty.training.music3_core.adapters import adapter_parameters, inject_lora, load_adapter, save_adapter


class _TinyAR(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(3, 3, bias=False)


def test_native_warmstart_reuses_loaded_lora_and_preserves_metadata(tmp_path: Path) -> None:
    source = _TinyAR()
    inject_lora(source, rank=2, alpha=7, dropout=0.125, target_modules=["q_proj"])
    source_parameters = adapter_parameters(source)
    source_parameters[0].data.fill_(0.25)
    source_parameters[1].data.fill_(0.5)
    adapter = save_adapter(
        source, tmp_path / "adapter", rank=2, alpha=7, dropout=0.125,
        target_modules=["q_proj"],
    )
    target = _TinyAR()
    load_adapter(target, adapter)
    target.requires_grad_(False)
    before = [parameter.detach().clone() for parameter in adapter_parameters(target)]

    spec = _activate_native_adapter(target, adapter.parent)

    after = adapter_parameters(target)
    assert len(after) == 2
    assert all(parameter.requires_grad for parameter in after)
    assert all(torch.equal(actual, expected) for actual, expected in zip(after, before))
    assert spec == {"rank": 2, "alpha": 7, "dropout": 0.125, "target_modules": ["q_proj"]}
    assert target.q_proj.dropout.p == 0.125
    assert not any("lora_a.lora_a" in name or "lora_b.lora_b" in name for name, _ in target.named_parameters())


def test_merged_peft_style_model_has_no_native_adapter_to_reuse(tmp_path: Path) -> None:
    model = _TinyAR()
    metadata = tmp_path / "adapter_config.json"
    metadata.write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")

    assert _activate_native_adapter(model, tmp_path) is None


def test_bundle_save_preserves_loaded_component_specs_and_reloads(tmp_path: Path) -> None:
    ar = _TinyAR()
    depth = _TinyAR()
    inject_lora(ar, rank=2, alpha=7, dropout=0.125, target_modules=["q_proj"])
    inject_lora(depth, rank=1, alpha=5, dropout=0.25, target_modules=["q_proj"])
    ar_spec = {"rank": 2, "alpha": 7, "dropout": 0.125, "target_modules": ["q_proj"]}
    depth_spec = {"rank": 1, "alpha": 5, "dropout": 0.25, "target_modules": ["q_proj"]}
    output = tmp_path / "bundle"
    config = SimpleNamespace(lora=SimpleNamespace(rank=9, alpha=18, dropout=0.0))

    _save_ar_bundle(ar, depth, output, config, ar_spec, depth_spec, {"epoch": 1, "global_step": 1})

    ar_metadata = json.loads((output / "ar" / "adapter_config.json").read_text(encoding="utf-8"))
    depth_metadata = json.loads((output / "depth" / "adapter_config.json").read_text(encoding="utf-8"))
    assert (ar_metadata["rank"], ar_metadata["alpha"]) == (2, 7)
    assert (depth_metadata["rank"], depth_metadata["alpha"]) == (1, 5)
    reloaded_ar, reloaded_depth = _TinyAR(), _TinyAR()
    load_adapter(reloaded_ar, output / "ar")
    load_adapter(reloaded_depth, output / "depth")
    assert reloaded_ar.q_proj.lora_a.out_features == 2
    assert reloaded_depth.q_proj.lora_a.out_features == 1
