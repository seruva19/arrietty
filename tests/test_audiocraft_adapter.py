from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.audiocraft_runtime import load_adapter


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    import sys

    config = SimpleNamespace(trainer=SimpleNamespace(backend="magnet", model_variant="magnet-small-10secs"))
    payload = {"format": "arrietty-audiocraft-lora-v1", "backend": "magnet",
               "base_model": "magnet-small-10secs", "peft": {"r": 2}}
    (tmp_path / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")
    state = {"transformer.lora_A.weight": torch.ones(2, 3)}
    expected = {key: torch.zeros_like(value) for key, value in state.items()}
    applied = []
    injected = []
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=lambda **kw: kw,
        inject_adapter_in_model=lambda peft, lm: injected.append(peft),
        get_peft_model_state_dict=lambda lm: expected,
        set_peft_model_state_dict=lambda lm, values: applied.append(values) or
        SimpleNamespace(unexpected_keys=[], missing_keys=[])))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=lambda path: state.copy()))
    return config, tmp_path, payload, state, injected, applied


def test_matching_adapter_loads(adapter):
    config, path, _, state, injected, applied = adapter
    load_adapter(config, object(), path)
    assert injected == [{"r": 2}]
    assert applied == [state]


@pytest.mark.parametrize("field,value", [("backend", "audiogen"), ("base_model", "magnet-medium-10secs"),
                                         ("format", "unknown"), ("peft", None)])
def test_adapter_rejects_metadata_before_injection(adapter, field, value):
    config, path, payload, _, injected, applied = adapter
    payload[field] = value
    (path / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_adapter(config, object(), path)
    assert injected == applied == []


@pytest.mark.parametrize("corruption", ["missing", "extra", "shape", "dtype", "nan", "inf"])
def test_adapter_rejects_bad_tensor_before_application(adapter, corruption):
    config, path, _, state, _, applied = adapter
    key = next(iter(state))
    if corruption == "missing":
        state.clear()
    elif corruption == "extra":
        state["unexpected"] = torch.zeros(1)
    elif corruption == "shape":
        state[key] = torch.zeros(3, 2)
    elif corruption == "dtype":
        state[key] = state[key].double()
    else:
        state[key][0, 0] = float(corruption)
    with pytest.raises(ConfigError):
        load_adapter(config, object(), path)
    assert not applied

