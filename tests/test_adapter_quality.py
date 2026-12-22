from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from arrietty.adapter_quality import inspect_adapter, inspect_adapter_tree


def test_adapter_validator_accepts_nonzero_safetensors(tmp_path: Path) -> None:
    target = tmp_path / "adapter_model.safetensors"
    save_file({"layer.lora_A.weight": torch.ones(32, 32)}, target)
    report = inspect_adapter(target)
    assert report["ok"]
    assert report["nonzero_parameters"] == 1024
    assert inspect_adapter_tree(tmp_path)["ok"]


def test_adapter_validator_rejects_zero_tensors(tmp_path: Path) -> None:
    target = tmp_path / "lora.pt"
    torch.save({"layer.lora_A.weight": torch.zeros(4)}, target)
    assert not inspect_adapter(target)["ok"]


def test_adapter_tree_prefers_final_adapter(tmp_path: Path) -> None:
    final_dir = tmp_path / "final_adapter"
    final_dir.mkdir()
    save_file({"lora": torch.ones(32, 32)}, final_dir / "adapter_model.safetensors")
    stale = tmp_path / "checkpoints" / "epoch-0001"
    stale.mkdir(parents=True)
    save_file({"lora": torch.zeros(2, 2)}, stale / "adapter_model.safetensors")

    report = inspect_adapter_tree(tmp_path)

    assert report["ok"]
    assert len(report["adapters"]) == 1
    assert "final_adapter" in report["adapters"][0]["path"]


def test_adapter_gate_policy_can_report_small_zero_file_without_rejecting(tmp_path: Path) -> None:
    target = tmp_path / "lora.pt"
    torch.save({"layer.lora_A.weight": torch.zeros(1)}, target)

    strict = inspect_adapter_tree(target)
    report_only = inspect_adapter_tree(
        target,
        minimum_bytes=0,
        require_tensors=True,
        require_nonzero=False,
        require_finite=True,
    )

    assert strict["ok"] is False
    assert report_only["ok"] is True
    assert len(report_only["adapters"]) == 1


def test_adapter_tree_decodes_native_midigpt_a_b_safetensors(tmp_path: Path) -> None:
    final_dir = tmp_path / "final_adapter"
    final_dir.mkdir()
    target = final_dir / "adapter.safetensors"
    tensors = {
        "transformer.h.0.attn.c_attn.a": torch.ones(32, 4),
        "transformer.h.0.attn.c_attn.b": torch.full((4, 32), 0.25),
        "transformer.h.0.mlp.c_fc.a": torch.ones(32, 4),
        "transformer.h.0.mlp.c_fc.b": torch.full((4, 32), -0.125),
    }
    save_file(tensors, target)

    report = inspect_adapter_tree(tmp_path)

    assert report["ok"] is True
    assert len(report["adapters"]) == 1
    adapter = report["adapters"][0]
    assert adapter["path"] == str(target.resolve())
    assert adapter["tensor_count"] == len(tensors)
    assert adapter["parameters"] == sum(tensor.numel() for tensor in tensors.values())
    assert adapter["nonzero_parameters"] == adapter["parameters"]
    assert set(adapter["top_level_keys"]) == set(tensors)
    assert any(name.endswith(".b") for name in adapter["top_level_keys"])


@pytest.mark.parametrize(
    ("bad_value", "issue"),
    [
        (0.0, "all adapter tensors are zero"),
        (float("nan"), "adapter contains non-finite values"),
    ],
)
def test_native_adapter_keeps_strict_value_gates(
    tmp_path: Path, bad_value: float, issue: str
) -> None:
    target = tmp_path / "adapter.safetensors"
    save_file(
        {
            "transformer.h.0.attn.c_attn.a": torch.full((32, 32), bad_value),
            "transformer.h.0.attn.c_attn.b": torch.full((32, 32), bad_value),
        },
        target,
    )

    report = inspect_adapter_tree(tmp_path)

    assert report["ok"] is False
    assert issue in report["adapters"][0]["issues"]
