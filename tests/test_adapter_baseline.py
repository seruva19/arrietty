from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from arrietty.training.adapter_baseline import materialize_zero_adapter


def test_materialize_zero_safetensors_adapter_directory(tmp_path: Path) -> None:
    source = tmp_path / "adapter"
    source.mkdir()
    (source / "adapter_config.json").write_text('{"rank": 2}', encoding="utf-8")
    save_file({"lora_a": torch.ones(2, 3), "lora_b": torch.full((3, 2), 4.0)}, source / "adapter_model.safetensors")

    baseline = materialize_zero_adapter(source, tmp_path / "working")

    tensors = load_file(baseline / "adapter_model.safetensors")
    assert all(tensor.count_nonzero().item() == 0 for tensor in tensors.values())
    assert (baseline / "adapter_config.json").read_text(encoding="utf-8") == '{"rank": 2}'
    assert all(tensor.count_nonzero().item() > 0 for tensor in load_file(source / "adapter_model.safetensors").values())


def test_materialize_zero_torch_adapter_file(tmp_path: Path) -> None:
    source = tmp_path / "lora.pt"
    torch.save({"weights": {"up": torch.ones(3), "down": torch.ones(2)}, "step": 4}, source)

    baseline = materialize_zero_adapter(source, tmp_path / "working")

    payload = torch.load(baseline, map_location="cpu", weights_only=False)
    assert payload["weights"]["up"].count_nonzero().item() == 0
    assert payload["weights"]["down"].count_nonzero().item() == 0
    assert payload["step"] == 4


def test_materialize_zero_adapter_file_copies_sibling_config(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    weights = source / "adapter_model.safetensors"
    save_file({"layer.lora_a.weight": torch.ones(2, 3)}, weights)
    (source / "adapter_config.json").write_text('{"target_modules":["to_qkv"]}', encoding="utf-8")

    baseline = materialize_zero_adapter(weights, tmp_path / "working")

    assert baseline.parent.joinpath("adapter_config.json").read_text(encoding="utf-8") == '{"target_modules":["to_qkv"]}'


def test_zero_adapter_rejects_executable_pickle(tmp_path: Path) -> None:

    marker = tmp_path / "pickle-executed"

    class Payload:
        def __reduce__(self):
            return eval, (f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')",)

    source = tmp_path / "untrusted.pt"
    torch.save({"payload": Payload()}, source)
    with pytest.raises(pickle.UnpicklingError):
        materialize_zero_adapter(source, tmp_path / "zero")
    assert not marker.exists()
