"""Fail-closed loading checks for the pinned VampNet releases."""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.training import vampnet_weights as weights


def _compatibility_model():
    import torch

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_layers = 1
            self.released = torch.nn.Parameter(torch.ones(2))
            for index in range(5):
                module = torch.nn.Module()
                module.register_parameter("lora_A", torch.nn.Parameter(torch.ones(1)))
                module.register_parameter("lora_B", torch.nn.Parameter(torch.zeros(1)))
                self.add_module(f"linear_{index}", module)

    return Model()


def test_restricted_payload_requires_exact_typed_metadata(monkeypatch, tmp_path: Path) -> None:
    import torch

    payload = {
        "state_dict": {"weight": torch.ones(1)},
        "metadata": {"kwargs": {"flash_attn": False, "rates": [2, 4]}},
    }
    calls = []

    def restricted_load(*args, **kwargs):
        calls.append((args, kwargs))
        return payload
    monkeypatch.setattr(torch, "load", restricted_load)
    weights._restricted_payload(
        tmp_path / "coarse.pth",
        expected_kwargs={"flash_attn": False, "rates": [2, 4]},
        expected_tensors=1,
    )
    assert len(calls) == 1
    assert calls[0][1] == {"map_location": "cpu", "weights_only": True}
    payload["metadata"]["kwargs"]["flash_attn"] = 0
    with pytest.raises(ConfigError, match="constructor metadata"):
        weights._restricted_payload(
            tmp_path / "coarse.pth",
            expected_kwargs={"flash_attn": False, "rates": [2, 4]},
            expected_tensors=1,
        )


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda state: state.update({"extra": state["released"].clone()}), "unexpected tensors"),
        (lambda state: state.pop("released"), "compatibility surface"),
        (lambda state: state.__setitem__("released", state["released"].double()), "geometry mismatch"),
    ],
)
def test_strict_state_rejects_release_inventory_changes(mutation, message: str) -> None:
    model = _compatibility_model()
    state = {"released": model.state_dict()["released"].clone()}
    mutation(state)
    with pytest.raises(ConfigError, match=message):
        weights._strict_state(model, state, compatible_loralib_missing=True)


def test_strict_state_supplies_only_neutral_release_compatibility_parameters() -> None:
    model = _compatibility_model()
    weights._strict_state(
        model,
        {"released": model.state_dict()["released"].clone()},
        compatible_loralib_missing=True,
    )
    model.linear_0.lora_B.data.fill_(1)
    with pytest.raises(ConfigError, match="not neutral"):
        weights._strict_state(
            model,
            {"released": model.state_dict()["released"].clone()},
            compatible_loralib_missing=True,
        )


def test_freeze_excludes_upstream_loralib_parameters_from_the_peft_adapter() -> None:
    import torch

    base = _compatibility_model()

    class Wrapped(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base
            own = torch.nn.Module()
            own.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
            adapter = torch.nn.Module()
            adapter.add_module("default", own)
            self.add_module("lora_A", adapter)

        def get_base_model(self):
            return self.base

    wrapped = Wrapped()
    frozen = weights.freeze_upstream_loralib_parameters(wrapped)
    assert len(frozen) == 10
    assert all(name.endswith((".lora_A", ".lora_B")) for name in frozen)
    assert wrapped.lora_A.default.weight.requires_grad
    assert all(not parameter.requires_grad for name, parameter in wrapped.named_parameters()
               if name in frozen)


def test_adapter_inventory_rejects_upstream_loralib_tensors(monkeypatch) -> None:
    class Base:
        n_layers = 1

    class Wrapped:
        def get_base_model(self):
            return Base()

    clean = {
        f"layer.{index}.lora_{side}.weight": object()
        for index in range(4) for side in ("A", "B")
    }
    monkeypatch.setattr(
        "peft.utils.save_and_load.get_peft_model_state_dict", lambda model: clean,
    )
    assert len(weights.validate_peft_adapter_state(Wrapped())) == 8
    contaminated = dict(clean)
    contaminated.pop(next(iter(contaminated)))
    contaminated["layer.base_layer.lora_A"] = object()
    monkeypatch.setattr(
        "peft.utils.save_and_load.get_peft_model_state_dict", lambda model: contaminated,
    )
    with pytest.raises(ConfigError, match="adapter tensor inventory"):
        weights.validate_peft_adapter_state(Wrapped())

    unpaired = {
        **{f"layer.{index}.lora_A.weight": object() for index in range(4)},
        **{f"other.{index}.lora_B.weight": object() for index in range(4)},
    }
    monkeypatch.setattr(
        "peft.utils.save_and_load.get_peft_model_state_dict", lambda model: unpaired,
    )
    with pytest.raises(ConfigError, match="not paired"):
        weights.validate_peft_adapter_state(Wrapped())


def test_restricted_load_failure_has_no_unsafe_retry(monkeypatch, tmp_path: Path) -> None:
    import torch

    calls = []

    def reject(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("restricted loader refused the payload")
    monkeypatch.setattr(torch, "load", reject)
    with pytest.raises(ConfigError, match="not restricted-loadable"):
        weights._restricted_payload(
            tmp_path / "coarse.pth", expected_kwargs={}, expected_tensors=0,
        )
    assert len(calls) == 1
    assert calls[0][1] == {"map_location": "cpu", "weights_only": True}


def test_codec_uses_supplied_verified_lac_class(monkeypatch, tmp_path: Path) -> None:
    import torch

    class Codec(torch.nn.Module):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            self.metadata = None
            self.kwargs = kwargs

    state: dict[str, object] = {}
    monkeypatch.setattr(weights, "_verified_release_path", lambda path, name: path)
    monkeypatch.setattr(
        weights, "_restricted_payload",
        lambda path, **kwargs: (state, {"kwargs": dict(weights._CODEC_KWARGS)}),
    )
    monkeypatch.setattr(weights, "_strict_state", lambda model, payload, **kwargs: None)
    codec = weights.load_vampnet_codec(tmp_path / "codec.pth", Codec)
    assert type(codec) is Codec
    assert codec.kwargs == weights._CODEC_KWARGS
